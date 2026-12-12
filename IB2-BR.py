# This is a sample Python script.

# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.
# This is a sample Python script.

from multiprocessing import Pool
import pandas as pd
import numpy as np
from numpy.linalg import norm
from time import time


number_of_attributes=2
number_of_classes=2
# reduction_rate_list=[]


def eucleid(pointA,pointB):#CALCULATE EUKLIDIEAN DISTANCE BETWEEN TWO POINTS
    # converting points in
    # numpy arrays
    point1 = pointA.to_numpy()
    point2 = pointB.to_numpy()
    dist = np.linalg.norm(point2 - point1, axis=1)
    # printing Euclidean distance
    return np.argmin(dist)

#CALCULATE CNN FOR SINGLE LABEL

def cnn(df,number_of_attributes,class_index):
    cs_set = pd.DataFrame()
    firstElement = pd.DataFrame([df.loc[0]])
    cs_set = pd.concat([cs_set, firstElement], axis=0, ignore_index=True)#ADD FIRST INSTANCE IN  CS_SET
    df = df.iloc[1:, :]#NEW DF WITHOUT FIRST INSTANCE
    df.reset_index(drop=True, inplace=True)#RESET INDEX IN NEW DF
    # while True:
    #     insertion_flag = False#FLAG CHANGE ONLY IF I PUT AN INSTANCE IN CS_SET
    for i in range(0, df.shape[0]):
        min_distance_index = eucleid(df.iloc[i, 0:number_of_attributes], cs_set.iloc[:, 0:number_of_attributes])

        if (cs_set.iloc[min_distance_index, class_index] != df.iloc[i, class_index]):
            tempElement = pd.DataFrame([df.loc[i]])
            cs_set = pd.concat([cs_set, tempElement], axis=0, ignore_index=True)
            # insertion_flag = True
            df.drop(i)
            print('cs_set:', cs_set)

        # if (insertion_flag == False):
        #     break
        df.reset_index(drop=True, inplace=True)
    return pd.concat([cs_set.iloc[:,0:number_of_attributes], cs_set.iloc[:,class_index]], axis=1, ignore_index=True)

start = time()


def multilab_cnn(aDataframe,number_of_attributes,number_of_classes):
    cs_set_dataframe_list = []
    for i in range(0, number_of_classes):
        cs_set_dataframe_list.append(cnn(aDataframe, number_of_attributes, number_of_attributes + i))

    result = cs_set_dataframe_list[0].loc[cs_set_dataframe_list[0][number_of_attributes] == 1]
    result.reset_index(drop=True, inplace=True)
    for i in range(1, number_of_classes):
        temp = cs_set_dataframe_list[i].loc[cs_set_dataframe_list[i][number_of_attributes] == 1]
        temp.reset_index(drop=True, inplace=True)
        result = pd.merge(result, temp, how='outer', on=list(range(0, number_of_attributes)))


    result = result.fillna(0)#OPOU  YPARXEI TIMH naN PIGAINE KAI BALE THN TIMH 0

    return result

def do_work(adataframe,number_of_attributes,number_of_classes,file_name):
    reduction_rate_list = []
    result = multilab_cnn(adataframe, number_of_attributes, number_of_classes)
    reduction_rate=(1-result.shape[0]/adataframe.shape[0])*100
    reduction_rate_list.append(reduction_rate)
    print(result)
    result.to_csv(file_name, encoding='utf-8',header=False, index=False)

    return reduction_rate_list


if __name__ == '__main__':
    # df1 = pd.read_csv('d_emotions_norm_tr1.csv', header=None)  # *************get data from start
    # # df_1_1 = df1[:len(df1)//5]  # *************
    # df2 = pd.read_csv('d_emotions_norm_tr2.csv', header=None)  # *************get data from start
    # # df_1_2 = df2[:len(df2) // 5]  # *************
    # df3 = pd.read_csv('d_emotions_norm_tr3.csv',header=None) # *************get data from start
    # # df_1_3 = df3[:len(df3) // 5]  # *************
    # df4 = pd.read_csv('d_emotions_norm_tr4.csv',header=None) # *************get data from start
    # # df_1_4 = df4[:len(df4) // 5]  # *************
    # df5 = pd.read_csv('d_emotions_norm_tr5.csv',header=None) # *************get data from start
    # # df_1_5 = df5[:len(df5) // 5]  # *************
    df1 = pd.read_csv('prototype.csv', header=None)
    df2 = pd.read_csv('prototype.csv', header=None)
    df3 = pd.read_csv('prototype.csv', header=None)
    df4 = pd.read_csv('prototype.csv', header=None)
    df5 = pd.read_csv('prototype.csv', header=None)
    pool = Pool(processes=5)
    reduction_rate_list = pool.starmap(do_work, [(df1, number_of_attributes, number_of_classes, 'emotions_ib2-br1.csv'),
                                                 (df2, number_of_attributes, number_of_classes, 'emotions_ib2-br2.csv'),
                                                 (df3, number_of_attributes, number_of_classes, 'emotions_ib2-br3.csv'),
                                                 (df4, number_of_attributes, number_of_classes, 'emotions_ib2-br4.csv'),
                                                 (df5, number_of_attributes, number_of_classes, 'emotions_ib2-br5.csv')])
    pool.close()
    pool.join()

    #############################Reduction_rate#################
    reduction_rate_sum = 0

    reduction_rate_list = [reduction_rate for reduction_rate_l in reduction_rate_list for reduction_rate in reduction_rate_l]

    for r in reduction_rate_list:  # athroisma ton hamming loss
        reduction_rate_sum += r

    average_reduction_rate = reduction_rate_sum / 5  # mesos oros ton hamming loss

    print('average_reduction_rate', str(round(average_reduction_rate, 2)) + "%")
    print(f'Time taken to run: {time() / 60 - start / 60} minutes')




